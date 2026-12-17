
from loguru import logger
import fiftyone as fo
import geopandas as gpd
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
import click
import pandas as pd

def export_view_to_geopackage(
    dataset_name: str,
    labels_path: str,
    output_path: str,
    tags: Optional[List[str]] = None,
    label_tags: Optional[List[str]] = None,
    id_col: str = "geom_id",
    fo_field: str = "geom_id",
    tag_column: Optional[str] = "sample_tags"
) -> Dict[str, Any]:
    """
    Export tagged samples/detections from FiftyOne to a new GeoPackage.

    Works with both image classification and COCO detection datasets. Automatically
    detects the dataset type and extracts IDs from the appropriate level (sample or detection).

    Args:
        dataset_name: Name of the FiftyOne dataset.
        labels_path: Path to the original GeoPackage (source of geometries).
        output_path: Path to the output GeoPackage.
        tags: List of sample tags to filter by (OR logic - any tag matches).
        label_tags: List of label tags to filter by (for detections).
        id_col: Column name in GeoPackage serving as unique ID (default: "geom_id").
        fo_field: Field name in FiftyOne containing the unique ID (default: "geom_id").
        tag_column: Name of column to add containing tag names. Set to None to disable.
                   Default changed to "sample_tags" for clarity.

    Returns:
        Dictionary with export statistics including:
        - num_exported: Number of geometries exported
        - num_source: Total geometries in source GeoPackage
        - tags_found: Set of unique tags found in exported data
        - dataset_type: Detected dataset type ("image_classification" or "detection")

    CLI Usage:
        uv run fiftyone-tools export-view --dataset-name my_dataset \\
            --labels source.gpkg --output tagged.gpkg --tags mountain forest

    Python Usage:
        from fiftyone_tools.export import export_view_to_geopackage

        stats = export_view_to_geopackage(
            dataset_name="image_classification_tiles_rasmark",
            labels_path="./tiles_index.gpkg",
            output_path="./tagged_tiles.gpkg",
            tags=["mountain", "coastline"]
        )
        print(f"Exported {stats['num_exported']} geometries")
    """
    if not fo.dataset_exists(dataset_name):
        raise ValueError(f"Dataset '{dataset_name}' not found.")

    dataset = fo.load_dataset(dataset_name)
    view = dataset

    # Detect dataset type
    dataset_type = "detection"  # Default
    if hasattr(dataset, 'media_type') and dataset.media_type == "image":
        # Check if it has classification field vs detections
        schema = dataset.get_field_schema()
        has_detections = any(field in schema for field in ["categories_segmentations", "segmentations", "predictions", "detections"])
        has_classification = "classification" in schema

        if has_classification and not has_detections:
            dataset_type = "image_classification"

    logger.info(f"Detected dataset type: {dataset_type}")

    # Filter by sample tags
    if tags:
        logger.info(f"Filtering by sample tags: {tags}")
        view = view.match_tags(tags)

    # Filter by label tags (if applicable for detection datasets)
    if label_tags:
        if dataset_type == "image_classification":
            logger.warning("Label tags not applicable for image classification datasets. Ignoring.")
        else:
            logger.info(f"Filtering by label tags: {label_tags}")
            view = view.match_labels(tags=label_tags)

    logger.info(f"Found {len(view)} samples after filtering.")

    if len(view) == 0:
        logger.info("No samples found matching criteria. Exiting.")
        return {"num_exported": 0, "num_source": 0, "tags_found": set(), "dataset_type": dataset_type}

    # Extract IDs and collect tags
    ids_to_export = set()
    id_to_tags = {}  # Maps ID to set of tags for that ID
    all_tags_found = set()  # Track all unique tags found

    # Check if fo_field is a sample-level field
    schema = view.get_field_schema()
    is_sample_field = fo_field in schema

    logger.info(f"Extracting IDs from field '{fo_field}'...")

    if is_sample_field or dataset_type == "image_classification":
        # It's a sample-level field (common for image classification datasets)
        logger.info(f"  Field '{fo_field}' found at sample level.")

        if tag_column:
            # Collect both IDs and tags
            for sample in view:
                try:
                    sample_id = sample[fo_field]
                    if sample_id is not None:
                        ids_to_export.add(sample_id)
                        # Collect all tags for this sample
                        sample_tags = sample.tags if hasattr(sample, 'tags') and sample.tags else []
                        if sample_id not in id_to_tags:
                            id_to_tags[sample_id] = set()
                        id_to_tags[sample_id].update(sample_tags)
                        all_tags_found.update(sample_tags)
                except Exception as e:
                    logger.warning(f"  Could not access {fo_field} on sample: {e}")
        else:
            # Just collect IDs (faster)
            try:
                ids = view.values(fo_field)
                # Remove None values
                ids_to_export.update([i for i in ids if i is not None])
            except Exception as e:
                logger.warning(f"  Could not extract values for {fo_field}: {e}")
    else:
        # It might be inside a label field (detection attribute)
        # We need to find which label field contains it. 
        # Typically "categories_segmentations" or "predictions"
        # Since the user might filter by label tags, we should look at detections.
        
        label_fields = []
        if "categories_segmentations" in schema:
            label_fields.append("categories_segmentations")
        elif "segmentations" in schema:
            label_fields.append("segmentations")
        elif "predictions" in schema:
            label_fields.append("predictions")
        
        found_in_labels = False
        for lf in label_fields:
            # Check if field exists in this label list
            # We iterate samples to be safe
            logger.info(f"Checking label field '{lf}' for attribute '{fo_field}'...")

            try:
                if tag_column:
                    # Iterate to collect both IDs and tags
                    for sample in view:
                        sample_tags = sample.tags if hasattr(sample, 'tags') and sample.tags else []
                        label_field = sample[lf]
                        if label_field and hasattr(label_field, 'detections'):
                            for det in label_field.detections:
                                if hasattr(det, fo_field):
                                    det_id = det[fo_field]
                                    if det_id is not None:
                                        ids_to_export.add(det_id)
                                        found_in_labels = True
                                        # Collect tags (both sample and label tags)
                                        if det_id not in id_to_tags:
                                            id_to_tags[det_id] = set()
                                        # Add sample tags
                                        id_to_tags[det_id].update(sample_tags)
                                        all_tags_found.update(sample_tags)
                                        # Add detection-specific tags
                                        det_tags = det.tags if hasattr(det, 'tags') and det.tags else []
                                        id_to_tags[det_id].update(det_tags)
                                        all_tags_found.update(det_tags)
                else:
                    # Just collect IDs (faster)
                    vals = view.values(f"{lf}.detections.{fo_field}")
                    # Flatten list of lists
                    flat_vals = [item for sublist in vals if sublist for item in sublist]
                    if flat_vals:
                        ids_to_export.update(flat_vals)
                        found_in_labels = True
            except Exception as e:
                logger.info(f"  Error accessing {lf}: {e}")

        if not found_in_labels and not is_sample_field:
             logger.info(f"Warning: Field '{fo_field}' not found in sample schema or common label fields.")

    logger.info(f"Extracted {len(ids_to_export)} unique IDs.")
    if all_tags_found:
        logger.info(f"Found tags: {sorted(all_tags_found)}")

    if not ids_to_export:
        logger.info("No IDs found. Exiting.")
        return {"num_exported": 0, "num_source": 0, "tags_found": all_tags_found, "dataset_type": dataset_type}

    # Load original GeoPackage
    logger.info(f"Loading source GeoPackage: {labels_path}")
    gdf = gpd.read_file(labels_path)
    num_source = len(gdf)

    # Verify ID column exists
    if id_col not in gdf.columns:
        raise ValueError(f"Column '{id_col}' not found in GeoPackage. Available: {list(gdf.columns)}")

    # Filter
    logger.info(f"Filtering GeoDataFrame...")
    # Handle type matching if necessary (string vs int)
    # Try to determine type from first element
    if len(ids_to_export) > 0:
        first_id = next(iter(ids_to_export))
        if isinstance(first_id, str) and pd.api.types.is_numeric_dtype(gdf[id_col]):
             # Try converting to match
             try:
                 ids_to_export = {float(x) if '.' in x else int(x) for x in ids_to_export}
             except:
                 pass
        elif isinstance(first_id, (int, float)) and pd.api.types.is_string_dtype(gdf[id_col]):
             ids_to_export = {str(x) for x in ids_to_export}

    filtered_gdf = gdf[gdf[id_col].isin(ids_to_export)].copy()

    logger.info(f"Filtered {len(filtered_gdf)} polygons (out of {len(gdf)} original).")

    if len(filtered_gdf) == 0:
        logger.warning("No records matched the extracted IDs.")
        return {"num_exported": 0, "num_source": num_source, "tags_found": all_tags_found, "dataset_type": dataset_type}

    # Add tag column if requested
    if tag_column:
        logger.info(f"Adding tag column '{tag_column}'...")
        # Map each ID to comma-separated tag string
        # Even if id_to_tags is empty, add the column with empty strings
        filtered_gdf[tag_column] = filtered_gdf[id_col].apply(
            lambda x: ", ".join(sorted(id_to_tags.get(x, set()))) if x in id_to_tags else ""
        )
        tags_added = (filtered_gdf[tag_column] != "").sum()
        logger.info(f"  Added tags to {tags_added} of {len(filtered_gdf)} features.")

    # Save
    logger.info(f"Saving to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    filtered_gdf.to_file(output_path, driver="GPKG")
    logger.success(f"Successfully exported {len(filtered_gdf)} geometries to {output_path}")

    # Return statistics
    return {
        "num_exported": len(filtered_gdf),
        "num_source": num_source,
        "tags_found": all_tags_found,
        "dataset_type": dataset_type,
        "output_path": str(output_path)
    }
