
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import rasterio.mask
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping, shape
from tqdm import tqdm
from loguru import logger
import json
import datetime
import re

class CocoDataset:
    pass # Removed in favor of functional approach

def init_coco_structure():
    return {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {
            "contributor": "",
            "date_created": datetime.datetime.now().isoformat(),
            "description": "Converted from GeoPackage",
            "url": "",
            "version": "1.0",
            "year": datetime.datetime.now().year
        },
        "categories": [],
        "images": [],
        "annotations": []
    }

def add_category(coco_data: dict, name: str, category_map: dict) -> int:
    if name not in category_map:
        cat_id = len(coco_data["categories"]) + 1
        coco_data["categories"].append({
            "id": cat_id,
            "name": name,
            "supercategory": ""
        })
        category_map[name] = cat_id
    return category_map[name]

def create_image_entry(image_id: int, file_name: str, width: int, height: int) -> dict:
    return {
        "id": image_id,
        "width": width,
        "height": height,
        "file_name": file_name,
        "license": 0,
        "flickr_url": "",
        "coco_url": "",
        "date_captured": 0
    }

def create_annotation_entry(ann_id: int, image_id: int, category_id: int, segmentation: list, bbox: list, area: float, **kwargs) -> dict:
    """
    Create a COCO annotation entry.

    Custom attributes (kwargs) are stored at the top level of the annotation,
    not nested in 'attributes', so FiftyOne can display them in the sidebar.
    """
    entry = {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": segmentation,
        "area": area,
        "bbox": bbox,
        "iscrowd": 0,
    }
    # Add custom attributes at top level for FiftyOne sidebar visibility
    # Sanitize field names (replace hyphens with underscores for valid Python identifiers)
    for key, value in kwargs.items():
        safe_key = key.replace("-", "_").replace(" ", "_")
        entry[safe_key] = value
    return entry

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def load_grid(grid_path: str) -> gpd.GeoDataFrame:
    """Load the grid system."""
    return gpd.read_file(grid_path)

def normalize_name(name: str) -> str:
    """Normalize class names to handle Norwegian characters and spaces."""
    if not isinstance(name, str):
        return str(name)
    name = name.replace('æ', 'ae').replace('Æ', 'Ae')
    name = name.replace('ø', 'oe').replace('Ø', 'Oe')
    name = name.replace('å', 'aa').replace('Å', 'Aa')
    name = name.replace(' ', '_')
    return name

def get_classes_from_labels(label_paths: List[str], label_col: str = "nin_name") -> Dict[str, int]:
    """
    Scans all label files to create a unified class mapping.
    Returns a dictionary mapping class name to integer ID.
    0 is reserved for background.
    """
    unique_labels = set()
    logger.info("Scanning labels to build class mapping...")
    for p in label_paths:
        gdf = gpd.read_file(p)
        if label_col in gdf.columns:
            # Apply normalization to unique values
            raw_labels = gdf[label_col].dropna().unique()
            normalized = {normalize_name(l) for l in raw_labels}
            unique_labels.update(normalized)
    
    # Sort for consistency
    sorted_labels = sorted(list(unique_labels))
    # 0 is background, so start at 1
    mapping = {label: idx + 1 for idx, label in enumerate(sorted_labels)}
    return mapping

def clip_raster(src: rasterio.io.DatasetReader, geometry, out_path: Path):
    """Clips a raster to a geometry and saves it."""
    out_image, out_transform = rasterio.mask.mask(src, [geometry], crop=True)
    out_meta = src.meta.copy()
    
    out_meta.update({
        "driver": "GTiff",
        "height": out_image.shape[1],
        "width": out_image.shape[2],
        "transform": out_transform
    })
    
    with rasterio.open(out_path, "w", **out_meta) as dest:
        dest.write(out_image)

def process_dataset(
    rgb_path: str,
    ae_path: str,
    labels_path: str,
    grid_path: str,
    output_dir: str,
    data_name: str = "data",
    labels_name: str = "labels",
    max_samples: Optional[int] = None
):
    """
    Main processing function.
    """
    # Create subdirectories
    # data_name/ -> RGB images (PNG for web)
    # data_name + "_tif"/ -> RGB images (GeoTIFF for analysis)
    # labels_name/ -> Labels (PNG masks)
    # ae/ -> Embeddings
    
    out_root = Path(output_dir)
    data_path = out_root / data_name
    data_tif_path = out_root / (data_name + "_tif")
    labels_out_path = out_root / labels_name
    ae_path_dir = out_root / "ae"

    dirs = [data_path, data_tif_path, labels_out_path, ae_path_dir]
    for d in dirs:
        ensure_dir(d)

    # Info COCO
    coco_data = init_coco_structure()
    category_map = {}
    image_id_counter = 1
    ann_id_counter = 1

    # Load Data
    logger.info("Loading data...")
    grid = load_grid(grid_path)
    
    # Load labels
    logger.info("Loading vector labels...")
    internal_gdf = gpd.read_file(labels_path)
    
    # Check CRS consistency
    with rasterio.open(rgb_path) as src:
        raster_crs = src.crs
    
    if grid.crs != raster_crs:
        grid = grid.to_crs(raster_crs)
    if internal_gdf.crs != raster_crs:
        internal_gdf = internal_gdf.to_crs(raster_crs)
        
    # Build Class Mapping
    # Only one label set now
    class_mapping = get_classes_from_labels([labels_path])
    
    # Register Categories in COCO
    # We invert the mapping to sort by ID for consistency? No, iterating keys is fine.
    # class_mapping is name -> id
    for name, cid in class_mapping.items():
        add_category(coco_data, name, category_map)

    # Save class mapping (legacy/helper)
    with open(out_root / "classes.json", "w") as f:
        json.dump(class_mapping, f, indent=2)
        
    logger.info(f"Found {len(class_mapping)} distinct classes.")

    # Iterate over tiles
    total = len(grid) if max_samples is None else min(len(grid), max_samples)
    
    logger.info("Processing tiles...")
    with rasterio.open(rgb_path) as src_rgb, rasterio.open(ae_path) as src_ae:
        for idx in tqdm(range(len(grid)), total=total):
            row = grid.iloc[idx]
            if max_samples and idx >= max_samples:
                break
                
            tile_geom = row.geometry
            tile_id = f"tile_{idx}" 
            
            # Clip RGB
            rgb_tif_out = data_tif_path / f"{tile_id}.tif"
            rgb_png_out = data_path / f"{tile_id}.png"
            
            try:
                # Use filled=False to identify the valid region mask
                out_masked, out_transform = rasterio.mask.mask(src_rgb, [tile_geom], crop=True, filled=False)
                
                # Filled data (fill with 0 for underlying values)
                out_image = out_masked.filled(0)
                
                # Check empty
                if out_image is None or out_image.size == 0 or np.all(out_image == 0):
                     continue

                # Get valid mask from the first band (True=Invalid in MaskedArray, so invert)
                # Ensure mask is 2D
                if out_masked.mask.ndim == 3:
                    valid_mask = ~out_masked.mask[0] 
                else: 
                    # If flattened or single band (unlikely for RGB but possible)
                    valid_mask = ~out_masked.mask

                height = out_image.shape[1]
                width = out_image.shape[2]

                # Save TIF (Ensure Nodata is set)
                rgb_meta = src_rgb.meta.copy()
                src_nodata = src_rgb.nodata if src_rgb.nodata is not None else 0
                
                rgb_meta.update({
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "transform": out_transform,
                    "nodata": src_nodata
                })
                with rasterio.open(rgb_tif_out, "w", **rgb_meta) as dest:
                    dest.write(out_image)
                    
                # Save PNG (RGBA with Transparency)
                img = np.transpose(out_image, (1, 2, 0)) # HWC
                if img.shape[2] > 3: img = img[:,:,:3]
                
                # Percentile Stretch (on RGB)
                if img.dtype != np.uint8:
                    out_png_rgb = np.zeros_like(img, dtype=np.uint8)
                    for i in range(img.shape[2]):
                        band = img[:, :, i]
                        p2, p98 = np.percentile(band, (2, 98))
                        denom = (p98 - p2)
                        if denom == 0: denom = 1
                        band_stretched = np.clip((band - p2) / denom * 255, 0, 255)
                        out_png_rgb[:, :, i] = band_stretched.astype(np.uint8)
                    img = out_png_rgb
                
                # Add Alpha Channel
                alpha = (valid_mask.astype(np.uint8) * 255)
                alpha = np.expand_dims(alpha, axis=-1) # (H, W, 1)
                
                img_rgba = np.concatenate([img, alpha], axis=-1) # (H, W, 4)
                
                # Save as PNG (RGBA)
                img_rgba_chw = np.transpose(img_rgba, (2, 0, 1))
                png_meta = rgb_meta.copy()
                png_meta.update({
                    "driver": "PNG",
                    "dtype": "uint8",
                    "count": 4,
                    "transform": out_transform,
                    "nodata": None # PNGs use Alpha, not nodata tag usually
                })
                with rasterio.open(rgb_png_out, "w", **png_meta) as dest:
                    dest.write(img_rgba_chw)
                
                # --- COCO Image Entry ---
                image_entry = create_image_entry(
                    image_id=image_id_counter,
                    file_name=rgb_png_out.name,
                    width=width,
                    height=height
                )
                coco_data["images"].append(image_entry)
                current_image_id = image_id_counter
                image_id_counter += 1

            except ValueError:
                continue
                
            # Clip AE (AlphaEarth)
            ae_out = ae_path_dir / f"{tile_id}.tif"
            try:
               out_image_ae, out_transform_ae = rasterio.mask.mask(src_ae, [tile_geom], crop=True)
               ae_meta = src_ae.meta.copy()
               ae_meta.update({
                    "driver": "GTiff",
                    "height": out_image_ae.shape[1],
                    "width": out_image_ae.shape[2],
                    "transform": out_transform_ae
                })
               with rasterio.open(ae_out, "w", **ae_meta) as dest:
                   dest.write(out_image_ae)
            except ValueError:
                pass

            # Internal Labels
            tile_internal = gpd.clip(internal_gdf, tile_geom)
            
            # --- COCO Annotations ---
            if not tile_internal.empty:
                inverse_transform = ~out_transform
                for _, feat in tile_internal.iterrows():
                    label_name = feat.get("nin_name")
                    if label_name:
                        label_name = normalize_name(label_name)
                    
                    if label_name in class_mapping:
                        cat_id = add_category(coco_data, label_name, category_map)
                        
                        geom = feat.geometry
                        # Geom is in CRS. Transform to Pixels.
                        # Using shapely.affinity usually works but we need affine transform logic
                        
                        # Define a transform function for shapely
                        def transform_coords(x, y, z=None):
                            # rasterio ~transform returns (col, row) which corresponds to (x, y) in image space
                            # row, col = rasterio.transform.rowcol(out_transform, x, y)
                            # But we want floats.
                            cols, rows = inverse_transform * (x, y)
                            return cols, rows

                        # Apply transform
                        from shapely.ops import transform
                        geom_pixel = transform(transform_coords, geom)
                        
                        # Clip to image bounds to ensure valid COCO
                        # (gpd.clip above clips to the tile extent in CRS, 
                        # but floating point issues might leave slightly out of bounds pixels? 
                        # Or if we have a rotated transform? 
                        # Usually it's fine, but let's clamp just in case or assume it's good.)
                        
                        # Get bbox
                        minx, miny, maxx, maxy = geom_pixel.bounds
                        w = maxx - minx
                        h = maxy - miny
                        bbox = [minx, miny, w, h] # [x, y, width, height]
                        
                        # Area
                        area = geom_pixel.area
                        
                        # Segmentation
                        # COCO expects specific format: list of lists of flattened coordinates
                        segmentation = []
                        if geom_pixel.geom_type == 'Polygon':

                            # Flat format: [x1, y1, x2, y2, ...]
                            # geom_pixel.exterior.coords returns list of tuples
                            coords = list(geom_pixel.exterior.coords)
                            flat_coords = [val for sublist in coords for val in sublist]
                            segmentation.append(flat_coords)
                            # Handle holes? Usually COCO only supports Polygon separate lists.
                            for interior in geom_pixel.interiors:
                                coords = list(interior.coords)
                                flat_coords = [val for sublist in coords for val in sublist]
                                segmentation.append(flat_coords)

                        elif geom_pixel.geom_type == 'MultiPolygon':
                             for poly in geom_pixel.geoms:
                                coords = list(poly.exterior.coords)
                                flat_coords = [val for sublist in coords for val in sublist]
                                segmentation.append(flat_coords)
                                for interior in poly.interiors:
                                    coords = list(interior.coords)
                                    flat_coords = [val for sublist in coords for val in sublist]
                                    segmentation.append(flat_coords)
                                    
                        # Metadata (Any extra columns in feat)
                        # Filter out geometry and nin_name?
                        extras = feat.drop(["geometry", "nin_name"], errors='ignore').to_dict()
                        # Convert unsizable types if any (e.g. numpy ints to python ints)
                        for k, v in extras.items():
                            if hasattr(v, 'item'): 
                                extras[k] = v.item()

                        ann_entry = create_annotation_entry(
                            ann_id=ann_id_counter,
                            image_id=current_image_id,
                            category_id=cat_id,
                            segmentation=segmentation,
                            bbox=bbox,
                            area=area,
                            **extras
                        )
                        coco_data["annotations"].append(ann_entry)
                        ann_id_counter += 1
                    else:
                        logger.info(f"Skipping label {label_name}: not in class mapping or normalization issue.")
            else:
                 # Debug: Empty tile internal?
                 # print(f"Tile {tile_id}: No intersecting labels.")
                 pass

            # Save PNG masks (Existing logic)
            lbs_png_out = labels_out_path / f"{tile_id}.png"
            rasterize_vectors(
                tile_internal, 
                rgb_tif_out, 
                lbs_png_out, 
                class_mapping,
                driver="PNG"
            )

    # Export COCO structure
    logger.info("Exporting COCO annotations...")
    
    # Custom dumping to compact numerical arrays (bbox, segmentation)
    json_str = json.dumps(coco_data, indent=2)
    
    # Regex to find arrays of numbers and collapse them to one line
    # Matches [ followed by numbers/commas/spaces/minus followed by ]
    # Non-greedy match on content
    compact_json = re.sub(
        r'\[\s*([\d\.\,\s\-eE]+?)\s*\]', 
        lambda m: '[' + re.sub(r'\s+', ' ', m.group(1)).strip() + ']', 
        json_str
    )
    
    with open(out_root / "instances.json", "w") as f:
        f.write(compact_json)

    # Cleanup aux.xml files 
    logger.info("Cleaning up auxiliary XML files...")
    for d in [data_path, labels_out_path]:
        for xml_file in d.glob("*.aux.xml"):
            xml_file.unlink()


def rasterize_vectors(
    vectors: gpd.GeoDataFrame,
    reference_path: Path,
    out_path: Path,
    class_mapping: Dict[str, int],
    label_col: str = "nin_name",
    driver: str = "GTiff" # Default, but we can override
):
    """
    Rasterizes vectors matching the extent and resolution of the reference raster.
    """
    with rasterio.open(reference_path) as src:
        meta = src.meta.copy()
        height, width = src.shape
        transform = src.transform
        
    shapes = []
    if not vectors.empty:
        for _, row in vectors.iterrows():
            raw_label = row[label_col]
            label_norm = normalize_name(raw_label) if raw_label else None
            
            if label_norm in class_mapping:
                val = class_mapping[label_norm]
                shapes.append((row.geometry, val))
    
    if not shapes:
        mask = np.zeros((height, width), dtype=rasterio.uint8)
    else:
        mask = rasterio.features.rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=rasterio.uint8
        )

    meta.update({
        "driver": driver,
        "count": 1,
        "dtype": rasterio.uint8,
        "height": height,
        "width": width,
        "transform": transform,
        "nodata": 0
    })
    
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(mask, 1)

