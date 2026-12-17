from loguru import logger
import fiftyone as fo
import fiftyone.brain as fob
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Any, Optional, List, Dict, Literal
import json
import os

# Import the dynamic field type inference function
from .config import infer_field_types_from_json


# Type aliases
AggregationMethod = str  # "mean", "median", "max", "min", or "percentile_XX" (e.g., "percentile_75")
EmbeddingMode = Literal["seg_mask", "bbox", "image"]


def create_embeddings_dict_from_field(
    dataset: fo.Dataset,
    embedding_field: str,
    is_detection_field: bool = True,
    label_field: str = "categories_segmentations"
) -> Dict[str, np.ndarray]:
    """
    Create a dictionary mapping sample IDs to embeddings arrays from a specific field.

    This is the correct format required by FiftyOne brain functions.

    Args:
        dataset: FiftyOne dataset
        embedding_field: Name of the embedding field (e.g., "ae_embeddings_segmentations_median")
        is_detection_field: Whether embeddings are at detection level (True) or sample level (False)
        label_field: Name of the label field containing detections

    Returns:
        Dictionary mapping sample_id -> array of embeddings
    """
    embeddings_dict = {}

    if not is_detection_field:
        # Sample-level embeddings
        for sample in dataset:
            if hasattr(sample, embedding_field):
                embedding = getattr(sample, embedding_field)
                if embedding is not None:
                    embeddings_dict[sample.id] = np.array(embedding)
    else:
        # Detection-level embeddings
        for sample in dataset:
            labels = getattr(sample, label_field, None)
            if labels and hasattr(labels, "detections"):
                sample_embeddings = []
                for det in labels.detections:
                    if hasattr(det, embedding_field):
                        embedding = getattr(det, embedding_field)
                        if embedding is not None:
                            sample_embeddings.append(np.array(embedding))

                if sample_embeddings:
                    # Store as sample_id -> num_patches x num_dims array
                    embeddings_dict[sample.id] = np.array(sample_embeddings)

    return embeddings_dict


def create_embeddings_dict(
    dataset: fo.Dataset,
    embedding_mode: str,
    aggregation_method: str,
    field_name: str = "categories_segmentations"
) -> Dict[str, np.ndarray]:
    """
    Create a dictionary mapping sample IDs to embeddings arrays.
    This function maps embedding modes to field names.
    """
    # Map embedding modes to field names
    if embedding_mode == "sample":
        embedding_field = f"ae_embeddings_sample_{aggregation_method}"
        is_detection_field = False
    elif embedding_mode == "segmentations":
        embedding_field = f"ae_embeddings_segmentations_{aggregation_method}"
        is_detection_field = True
    elif embedding_mode == "detections":
        embedding_field = f"ae_embeddings_detections_{aggregation_method}"
        is_detection_field = True
    else:
        logger.warning(f"Unknown embedding mode: {embedding_mode}. Use 'sample', 'segmentations', or 'detections'")
        return {}

    return create_embeddings_dict_from_field(dataset, embedding_field, is_detection_field, field_name)


def detect_available_embeddings(
    dataset: fo.Dataset,
    label_fields: List[str] = ["categories_segmentations", "categories_detections"]
) -> Dict[str, Dict]:
    """
    Detect all available embedding fields in the dataset.

    Returns a dictionary with embedding field information:
    {
        "field_name": {
            "level": "sample" or "detections" or "segmentations",
            "label_field": label field name if detection-level,
            "count": number of samples with this embedding
        }
    }
    """
    embeddings_info = {}

    # Check sample-level embeddings
    sample = dataset.first()
    if sample:
        for field_name in sample.field_names:
            if "ae_embeddings_" in field_name:
                # This is a sample-level embedding
                count = 0
                for s in dataset.select_fields(field_name):
                    if getattr(s, field_name) is not None:
                        count += 1
                if count > 0:
                    embeddings_info[field_name] = {
                        "level": "sample",
                        "label_field": None,
                        "count": count
                    }

    # Check detection-level embeddings
    for label_field in label_fields:
        if not dataset.has_sample_field(label_field):
            continue

        # Get first sample with detections to check fields
        for sample in dataset:
            labels = getattr(sample, label_field, None)
            if labels and hasattr(labels, "detections") and len(labels.detections) > 0:
                det = labels.detections[0]
                # Check all fields on the detection
                for field_name in dir(det):
                    if not field_name.startswith('_') and "ae_embeddings_" in field_name:
                        # Count samples with this embedding
                        count = 0
                        for s in dataset:
                            l = getattr(s, label_field, None)
                            if l and hasattr(l, "detections"):
                                for d in l.detections:
                                    if hasattr(d, field_name) and getattr(d, field_name) is not None:
                                        count += 1
                                        break
                        if count > 0:
                            # Determine level from label field name
                            if "segmentations" in label_field:
                                level = "segmentations"
                            elif "detections" in label_field:
                                level = "detections"
                            else:
                                level = "annotations"

                            key = f"{label_field}.{field_name}"
                            embeddings_info[key] = {
                                "level": level,
                                "label_field": label_field,
                                "field_name": field_name,
                                "count": count
                            }
                break

    return embeddings_info


def add_embeddings_and_fields(
    dataset: fo.Dataset,
    field_name: str = "categories_segmentations",
    embedding_mode: str = "seg_mask",
    aggregation_method: str = "median",
    embedding_fields: Optional[List[str]] = None,
    instances_path: Optional[Path] = None
):
    """
    Load pre-computed embeddings from COCO JSON and add them to detections.

    Note: Field registration is now handled automatically in from_dir() after COCO import.
    This function only handles copying pre-computed embeddings to the standard 'embedding' field.

    Args:
        dataset: FiftyOne dataset
        field_name: Name of the detection field containing segmentations
        embedding_mode: Embedding level: "seg_mask", "bbox", or "image"
        aggregation_method: Method used for aggregation (e.g., "median", "max", "mean")
        embedding_fields: Deprecated - kept for backwards compatibility
        instances_path: Deprecated - kept for backwards compatibility
    """
    logger.info(f"Loading pre-computed embeddings for mode '{embedding_mode}' with '{aggregation_method}' aggregation...")

    if embedding_mode == "image":
        # Image-level embeddings are stored at the sample level
        embedding_field = f"ae_embedding_image_{aggregation_method}"

        # Check if the field exists
        first_sample = dataset.first()
        if not first_sample or not hasattr(first_sample, embedding_field):
            logger.warning(f"No pre-computed image embeddings found in field '{embedding_field}'")
            logger.warning("Please run 'prepare-polygon' with image-level embeddings enabled")
            return

        # Image embeddings are already loaded from COCO JSON, nothing more to do
        logger.info(f"Image-level embeddings already loaded in field '{embedding_field}'")

        # Count how many samples have embeddings
        count = 0
        for sample in dataset:
            if hasattr(sample, embedding_field) and getattr(sample, embedding_field) is not None:
                count += 1
        logger.info(f"Found {count} samples with image-level embeddings")

    else:
        # Detection-level embeddings (seg_mask or bbox)
        precomputed_field = f"ae_embedding_{embedding_mode}_{aggregation_method}"

        # Check if pre-computed embeddings exist
        first_sample = dataset.first()
        if not first_sample or not hasattr(first_sample, field_name):
            logger.warning(f"No field '{field_name}' found in dataset")
            return

        labels = getattr(first_sample, field_name)
        if not labels or not hasattr(labels, "detections") or len(labels.detections) == 0:
            logger.warning("No detections found in first sample")
            return

        det = labels.detections[0]
        if not hasattr(det, precomputed_field):
            logger.error(f"No pre-computed embeddings found in field '{precomputed_field}'")
            logger.error("Please run 'prepare-polygon' with embedding computation enabled")
            return

        logger.info(f"Found pre-computed embeddings in field '{precomputed_field}'")

        # Copy pre-computed embeddings to the standard 'embedding' field
        loaded_count = 0
        for sample in tqdm(dataset, desc="Loading pre-computed embeddings"):
            labels = getattr(sample, field_name, None)
            if not labels or not hasattr(labels, "detections"):
                continue

            updated = False
            for det in labels.detections:
                if hasattr(det, precomputed_field):
                    embedding_value = getattr(det, precomputed_field)
                    if embedding_value:
                        # Store in the standard embedding field
                        det.embedding = embedding_value
                        updated = True
                        loaded_count += 1

            if updated:
                sample.save()

        # Count total detections
        total_detections = sum(
            len(getattr(sample, field_name).detections)
            for sample in dataset
            if getattr(sample, field_name, None) and hasattr(getattr(sample, field_name), "detections")
        )

        logger.info(f"Loaded {loaded_count} embeddings out of {total_detections} total detections")

        # Verify embeddings
        sample = dataset.first()
        if sample and getattr(sample, field_name) and getattr(sample, field_name).detections:
            det = getattr(sample, field_name).detections[0]
            if hasattr(det, 'embedding') and det.embedding is not None:
                dim = len(det.embedding)
                logger.info(f"✓ Embeddings successfully loaded: {dim} dimensions")
                if dim != 64:
                    logger.warning(f"Expected 64-dim AlphaEarth embeddings, got {dim}-dim")

    # Note: Field registration is now handled automatically in from_dir()
    # after COCO import via register_dynamic_fields()
    if embedding_fields:
        logger.debug(f"Field registration is now automatic - {len(embedding_fields)} fields already registered")


def register_dynamic_fields(
    dataset: fo.Dataset,
    field_name: str = "categories_segmentations",
    field_type_map: Optional[Dict[str, type]] = None
) -> Dict[str, type]:
    """
    [DEPRECATED] Register dynamic fields that were auto-imported from COCO JSON.

    NOTE: This function is no longer needed! Use dynamic=True parameter in add_dir() instead:
        dataset.add_dir(..., dynamic=True)

    This automatically registers all custom COCO fields during import.

    After add_dir() imports COCO data, custom fields exist as dynamic fields.
    This function detects them and registers them in the schema for UI visibility.

    Args:
        dataset: FiftyOne dataset
        field_name: Detection field name (e.g., "categories_segmentations")
        field_type_map: Optional pre-defined field type mappings

    Returns:
        Dictionary mapping detected fields to their types
    """
    logger.warning("register_dynamic_fields() is deprecated. Use add_dir(..., dynamic=True) instead!")
    from fiftyone import StringField, FloatField, IntField, BooleanField, ListField

    logger.info("Detecting dynamic fields from COCO import...")

    # Check if the field exists in the dataset
    schema = dataset.get_field_schema()
    if field_name not in schema:
        # Try alternative name (detections vs segmentations)
        alt_field_name = field_name.replace("_segmentations", "_detections")
        if alt_field_name in schema:
            field_name = alt_field_name
            logger.info(f"Using alternative field name: {field_name}")
        else:
            logger.warning(f"Field '{field_name}' not found in dataset schema")
            return {}

    # Get first sample with detections to scan for fields
    sample_with_detections = None
    for sample in dataset.iter_samples(progress=False):
        labels = getattr(sample, field_name, None)
        if labels and hasattr(labels, "detections") and len(labels.detections) > 0:
            sample_with_detections = sample
            break

    if not sample_with_detections:
        logger.warning("No sample with detections found")
        return {}

    labels = getattr(sample_with_detections, field_name)
    first_det = labels.detections[0]

    # Standard detection fields that should not be registered
    standard_fields = {
        'id', 'label', 'bounding_box', 'mask', 'mask_path',
        'confidence', 'index', 'tags', 'attributes',
        'iscrowd', 'supercategory', 'area', 'embedding'
    }

    # Known field type mappings (if not provided)
    if field_type_map is None:
        field_type_map = {
            'confidence_1': FloatField,
            'confidence_2': FloatField,
            'confidence_3': FloatField,
            'elevation_mean': FloatField,
            'elevation_std': FloatField,
            'slope_mean': FloatField,
            'slope_std': FloatField,
            'twi_mean': FloatField,
            'twi_std': FloatField,
            'area_m2': FloatField,
            'longitude': FloatField,
            'latitude': FloatField,
            'fylke': StringField,
            'kommune': StringField,
            'bioklimatisk_sone': StringField,
            'bioklimatisk_seksjon': StringField,
            'rgb_project': StringField,
            'dtm_project': StringField,
            'rgb_year': IntField,
            'dtm_year': IntField,
            'class_1': StringField,
            'class_2': StringField,
            'class_3': StringField,
            'uncertainty_category': StringField,
            'uncertainty_entropy': FloatField,
            'uncertainty_score': FloatField,
            'geom_id': IntField,
            'class_id': IntField,
        }

    detected_fields = {}

    # Get all field names from the detection
    detection_fields = [attr for attr in dir(first_det)
                       if not attr.startswith('_') and not callable(getattr(first_det, attr))]

    # Scan for dynamic fields
    for field_name_to_check in detection_fields:
        if field_name_to_check in standard_fields:
            continue

        # Skip embedding fields (they're handled separately)
        if field_name_to_check.startswith('ae_embedding_'):
            continue

        value = getattr(first_det, field_name_to_check, None)
        if value is None:
            continue

        # Determine type
        if field_name_to_check in field_type_map:
            detected_fields[field_name_to_check] = field_type_map[field_name_to_check]
        else:
            # Infer type from value
            if isinstance(value, bool):
                detected_fields[field_name_to_check] = BooleanField
            elif isinstance(value, int):
                detected_fields[field_name_to_check] = IntField
            elif isinstance(value, float):
                detected_fields[field_name_to_check] = FloatField
            elif isinstance(value, str):
                detected_fields[field_name_to_check] = StringField
            elif isinstance(value, list):
                detected_fields[field_name_to_check] = ListField
            else:
                # Default to string for unknown types
                detected_fields[field_name_to_check] = StringField

    # Register fields in schema
    if detected_fields:
        logger.info(f"Found {len(detected_fields)} dynamic fields to register:")
        for field_name_det, field_type in detected_fields.items():
            field_path = f"{field_name}.detections.{field_name_det}"

            if not dataset.has_sample_field(field_path):
                logger.info(f"  Registering {field_name_det} as {field_type.__name__}")
                dataset.add_sample_field(field_path, field_type)
            else:
                logger.debug(f"  {field_name_det} already registered")

        logger.info(f"✓ Schema registration complete - {len(detected_fields)} fields now visible in UI")
    else:
        logger.info("No dynamic fields found to register")

    return detected_fields


def add_image_metadata_from_coco(
    dataset: fo.Dataset,
    coco_json_path: str,
    skip_existing_fields: bool = True,
    sample_fields: Optional[List[str]] = None
):
    """
    Add custom image-level fields from COCO JSON to an existing FiftyOne dataset.

    This is necessary because FiftyOne's COCO importer with dynamic=True only imports
    custom annotation/detection fields, NOT custom image-level fields.

    The function matches images using file_name, which is robust to dataset shuffling
    since it uses the actual filename from filepath, not array indices.

    Args:
        dataset: FiftyOne dataset to add metadata to
        coco_json_path: Path to the COCO JSON file
        skip_existing_fields: If True, skip fields that already exist in schema
        sample_fields: If specified, only add these fields from COCO image metadata

    Returns:
        int: Number of samples updated with metadata
    """
    from fiftyone import StringField, FloatField, IntField, BooleanField

    logger.info(f"Loading COCO JSON from: {coco_json_path}")
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)

    if 'images' not in coco_data or not coco_data['images']:
        logger.warning("No images found in COCO JSON")
        return 0

    # Standard COCO image fields to exclude
    # Note: date_captured is NOT excluded because FiftyOne doesn't import it automatically
    standard_fields = {
        'id', 'width', 'height', 'file_name',
        'license', 'flickr_url', 'coco_url'
    }

    # Also exclude embedding fields (handled separately in from_dir)
    exclude_patterns = ['ae_embedding_image_']

    # Create lookup from file_name to custom metadata
    image_metadata = {}
    custom_fields = set()

    for img in coco_data['images']:
        file_name = img['file_name']
        # Use basename for matching - handles both absolute and relative paths
        basename = os.path.basename(file_name)

        # Collect all non-standard fields
        custom_data = {}
        for k, v in img.items():
            # Skip standard fields
            if k in standard_fields:
                continue
            # Skip embedding fields
            if any(k.startswith(pattern) for pattern in exclude_patterns):
                continue
            # If sample_fields is specified, only include those fields
            if sample_fields and k not in sample_fields:
                continue
            custom_data[k] = v

        if custom_data:
            # Use basename as key for matching with FiftyOne samples
            image_metadata[basename] = custom_data
            custom_fields.update(custom_data.keys())

    if not custom_fields:
        if sample_fields:
            logger.info(f"No fields matching sample_fields filter found in COCO JSON. Looking for: {sample_fields}")
        else:
            logger.info("No custom image-level fields found in COCO JSON")
        return 0

    if sample_fields:
        logger.info(f"Found {len(custom_fields)} custom image fields matching filter: {sorted(custom_fields)}")
    else:
        logger.info(f"Found {len(custom_fields)} custom image fields: {sorted(custom_fields)}")

    # Add fields to schema
    added_fields = []
    for field_name in sorted(custom_fields):
        if skip_existing_fields and dataset.has_sample_field(field_name):
            logger.debug(f"  Skipping existing field: {field_name}")
            continue

        # Determine field type from first non-None value
        sample_value = None
        for metadata in image_metadata.values():
            if field_name in metadata and metadata[field_name] is not None:
                sample_value = metadata[field_name]
                break

        if sample_value is None:
            logger.warning(f"  Skipping {field_name} - all values are None")
            continue

        # Infer field type
        if isinstance(sample_value, bool):
            field_type = BooleanField
        elif isinstance(sample_value, int):
            field_type = IntField
        elif isinstance(sample_value, float):
            field_type = FloatField
        elif isinstance(sample_value, str):
            field_type = StringField
        else:
            field_type = fo.Field  # Generic field for complex types

        dataset.add_sample_field(field_name, field_type)
        added_fields.append(field_name)
        logger.info(f"  Added field '{field_name}' as {field_type.__name__}")

    if not added_fields:
        logger.info("No new fields to add (all already exist)")
        if not skip_existing_fields:
            added_fields = list(custom_fields)

    # Populate the fields
    logger.info("Populating custom image metadata...")
    updated_count = 0

    for sample in tqdm(dataset.iter_samples(autosave=True), total=len(dataset)):
        # Use basename to match, robust to path variations
        file_name = os.path.basename(sample.filepath)

        if file_name in image_metadata:
            for field_name, value in image_metadata[file_name].items():
                # Always populate fields that are in custom_fields (from COCO JSON)
                # regardless of whether they're newly added or already existed
                if field_name in custom_fields:
                    setattr(sample, field_name, value)
            updated_count += 1

    logger.info(f"✓ Updated {updated_count}/{len(dataset)} samples with custom image metadata")

    # Log sample of values for verification
    if updated_count > 0:
        sample = dataset.first()
        logger.info("Sample values from first sample:")
        for field_name in list(custom_fields)[:5]:  # Show first 5 fields
            if hasattr(sample, field_name):
                value = getattr(sample, field_name)
                logger.info(f"  {field_name}: {value}")

    return updated_count


def filter_annotation_fields(
    dataset: fo.Dataset,
    annotation_fields: Optional[List[str]] = None,
    label_field: str = "categories"
) -> None:
    """
    Filter annotation fields to keep only specified fields.
    Fields containing 'embedding' in the name are always preserved.
    Standard fields (confidence, label, tags) are always kept.

    Args:
        dataset: FiftyOne dataset
        annotation_fields: List of fields to keep (None = keep all)
        label_field: Base label field name (e.g., 'categories')
    """
    if not annotation_fields:
        return

    logger.info(f"Filtering annotation fields to keep: {annotation_fields}")

    # The label_field parameter is now the actual field name (could be just "categories" or "categories_segmentations")
    field_name = label_field

    if not dataset.has_sample_field(field_name):
        logger.debug(f"Field {field_name} not found in dataset")
        return

    # Get the field schema for this detection/segmentation field
    field = dataset.get_field(field_name)
    if not hasattr(field, 'document_type'):
        logger.debug(f"Field {field_name} does not have document_type")
        return

    # Get all fields from the document type by examining first detection
    sample = dataset.first()
    if not sample or not sample[field_name] or not sample[field_name].detections:
        logger.warning(f"No detections found in {field_name}, skipping field filtering")
        return

    detection = sample[field_name].detections[0]
    doc_fields = detection.field_names

    # Determine which fields to delete
    fields_to_delete = []
    for doc_field_name in doc_fields:
        # Always keep these essential fields
        if doc_field_name in ['id', 'tags', 'label', 'bounding_box', 'mask',
                              'confidence', 'index', 'attributes', 'points']:
            continue

        # Always keep embedding fields
        if 'embedding' in doc_field_name.lower():
            logger.debug(f"  Keeping embedding field: {doc_field_name}")
            continue

        # Delete if not in annotation_fields
        if doc_field_name not in annotation_fields:
            fields_to_delete.append(doc_field_name)

    # Delete unwanted fields
    for doc_field_name in fields_to_delete:
        full_field_path = f"{field_name}.{doc_field_name}"
        try:
            logger.info(f"  Deleting field: {full_field_path}")
            dataset.delete_sample_field(full_field_path)
        except Exception as e:
            logger.warning(f"  Could not delete field {full_field_path}: {e}")

    logger.info("✓ Annotation field filtering complete")


def promote_annotation_fields(
    dataset: fo.Dataset,
    promote_fields: List[str],
    label_field: str = "categories_segmentations"
) -> None:
    """
    Copy annotation fields to sample level for single-annotation images.

    Args:
        dataset: FiftyOne dataset
        promote_fields: List of annotation fields to promote to sample level
        label_field: Label field containing annotations
    """
    if not promote_fields:
        return

    logger.info(f"Promoting annotation fields to sample level: {promote_fields}")

    promoted_count = 0
    skipped_multi = 0

    for sample in tqdm(dataset.iter_samples(autosave=True), total=len(dataset)):
        labels = getattr(sample, label_field, None)

        if not labels or not hasattr(labels, 'detections'):
            continue

        # Only promote if there's exactly one annotation
        if len(labels.detections) != 1:
            skipped_multi += 1
            continue

        det = labels.detections[0]

        # Promote specified fields
        for field_name in promote_fields:
            if hasattr(det, field_name):
                value = getattr(det, field_name)
                sample[field_name] = value

        promoted_count += 1

    logger.info(f"✓ Promoted fields for {promoted_count} samples")
    if skipped_multi > 0:
        logger.info(f"  Skipped {skipped_multi} samples with multiple annotations")


def from_dir(
    data_path: Path,
    dataset_name: str,
    dataset_type: str = "COCODetectionDataset",
    label_types: Optional[Any] = None,
    label_field: str = "categories",
    alpha_earth_path: Optional[str] = None,
    overwrite: bool = False,
    persistent: bool = True,
    max_samples: Optional[int] = None,
    exclude_fields: Optional[List[str]] = None,
    randomize: bool = False,
    promote_fields: Optional[List[str]] = None,
    sample_fields: Optional[List[str]] = None,
    annotation_fields: Optional[List[str]] = None,
    promote_annotations_to_sample_fields: Optional[List[str]] = None
) -> tuple[fo.Dataset, bool]:
    """
    Load a dataset from a directory structure created by prepare/prepare_polygon.

    Directory structure expected:
    data_path/
        data/           # RGB images (PNGs)
        data_tif/       # RGB images (GeoTIFFs) - optional
        labels/         # COCO JSON annotations
        ae/             # AlphaEarth embeddings (GeoTIFFs)

    Args:
        data_path: Root directory containing the dataset
        dataset_name: Name for the FiftyOne dataset
        dataset_type: Type of dataset ("COCODetectionDataset" or "FiftyOneImageClassificationDataset")
        label_types: For COCODetectionDataset, specify ["detections", "segmentations"] or "segmentations"
        label_field: Base name for label fields (default: "categories")
        alpha_earth_path: Optional alternative path for AlphaEarth embeddings
        overwrite: Whether to overwrite existing dataset
        persistent: Whether to persist the dataset
        max_samples: Maximum number of samples to load (for testing)
        exclude_fields: List of fields to exclude from the dataset
        randomize: Whether to randomize sample order when using max_samples
        promote_fields: List of fields to promote to sample-level (deprecated)
        sample_fields: List of image-level fields to import from COCO JSON
        annotation_fields: List of annotation fields to keep (embeddings always kept)
        promote_annotations_to_sample_fields: List of annotation fields to copy to sample level

    Returns:
        Tuple of (FiftyOne Dataset object, was_loaded flag)
        was_loaded is True if existing dataset was loaded, False if new dataset was created
    """
    data_path = Path(data_path)
    images_dir = data_path / "data"
    ae_dir = Path(alpha_earth_path) if alpha_earth_path else data_path / "ae"
    images_tif_dir = data_path / "data_tif"

    # Check paths
    assert images_dir.exists(), f"Images directory not found: {images_dir}"

    # Handle different dataset types
    if dataset_type == "FiftyOneImageClassificationDataset":
        # For image classification, labels.json is in the root
        json_path = data_path / "labels.json"
        assert json_path.exists(), f"Labels JSON not found: {json_path}"
        labels_dir = data_path  # For compatibility with rest of code
    else:
        # For COCO detection/segmentation datasets
        labels_dir = data_path / "labels"
        assert labels_dir.exists(), f"Labels directory not found: {labels_dir}"
        # Find COCO JSON (the one in labels/ folder is the main one used by FiftyOne)
        json_path = labels_dir / "instances.json"
        assert json_path.exists(), f"COCO JSON not found: {json_path}"

    # Load or create dataset
    if fo.dataset_exists(dataset_name):
        if overwrite:
            logger.info(f"Overwriting existing dataset: {dataset_name}")
            fo.delete_dataset(dataset_name)
        else:
            logger.info(f"Loading existing dataset: {dataset_name}")
            return fo.load_dataset(dataset_name), True  # Return tuple with was_loaded=True

    logger.info(f"Creating new dataset: {dataset_name}")
    dataset = fo.Dataset(name=dataset_name, persistent=persistent)

    # Handle different dataset types
    if dataset_type == "FiftyOneImageClassificationDataset":
        # Import image classification dataset
        logger.info("Importing image classification dataset...")

        # Import using FiftyOneImageClassificationDataset format
        dataset.add_dir(
            dataset_type=fo.types.FiftyOneImageClassificationDataset,
            dataset_dir=str(data_path),
            label_field="classification"  # Field name for labels
        )

        # Add attributes from labels.json to samples
        with open(json_path, 'r') as f:
            labels_data = json.load(f)

        for sample in dataset:
            tile_id = Path(sample.filepath).stem
            if tile_id in labels_data.get("labels", {}):
                label_info = labels_data["labels"][tile_id]

                # Add all attributes to the sample
                if "attributes" in label_info:
                    for key, value in label_info["attributes"].items():
                        sample[key] = value

            sample.save()

        # Skip COCO-specific processing
        actual_field_names = []
        field_name = None
    else:
        # Import COCO data
        logger.info("Importing COCO annotations...")

        # Load annotations and handle max_samples
        with open(json_path, 'r') as f:
            coco_data = json.load(f)

        # If max_samples is set, filter the images and annotations
        if max_samples and max_samples < len(coco_data['images']):
            logger.info(f"Limiting to {max_samples} samples (randomize={randomize})")

            # Select image IDs
            all_image_ids = [img['id'] for img in coco_data['images']]
            if randomize:
                import random
                selected_ids = set(random.sample(all_image_ids, max_samples))
            else:
                selected_ids = set(all_image_ids[:max_samples])

            # Filter images and annotations
            coco_data['images'] = [img for img in coco_data['images'] if img['id'] in selected_ids]
            coco_data['annotations'] = [ann for ann in coco_data['annotations'] if ann['image_id'] in selected_ids]

            # Save filtered JSON temporarily
            temp_json = labels_dir / "instances_filtered.json"
            with open(temp_json, 'w') as f:
                json.dump(coco_data, f)
            json_path = temp_json

        # Import COCO dataset with automatic dynamic field registration
        # Note: FiftyOne automatically appends "_detections" or "_segmentations" to the label field
        # label_types controls what gets imported from COCO (detections=bboxes, segmentations=polygons)
        if label_types:
            logger.info(f"Importing only label types: {label_types}")

        dataset.add_dir(
            dataset_type=fo.types.COCODetectionDataset,
            labels_path=str(json_path),
            data_path=str(images_dir),
            label_field=label_field,
            label_types=label_types,  # Controls what annotation types to import
            dynamic=True  # ✨ Automatically register custom COCO fields in schema!
        )

    # Determine actual field names based on dataset type and label_types
    if dataset_type != "FiftyOneImageClassificationDataset":
        # Only for COCO datasets
        # When len(label_types) == 1: field name = label_field
        # When len(label_types) > 1: field names = label_field + "_detections", label_field + "_segmentations"
        actual_field_names = []
        if label_types:
            if isinstance(label_types, str):
                label_types = [label_types]

            if len(label_types) == 1:
                # Single label type: field name is just the label_field
                actual_field_names = [label_field]
            else:
                # Multiple label types: field names have suffixes
                for lt in label_types:
                    if lt == "detections":
                        actual_field_names.append(f"{label_field}_detections")
                    elif lt == "segmentations":
                        actual_field_names.append(f"{label_field}_segmentations")
        else:
            # No label_types specified, check what fields were created
            if f"{label_field}_segmentations" in dataset.get_field_schema():
                actual_field_names.append(f"{label_field}_segmentations")
            if f"{label_field}_detections" in dataset.get_field_schema():
                actual_field_names.append(f"{label_field}_detections")
            if not actual_field_names and label_field in dataset.get_field_schema():
                actual_field_names.append(label_field)

    # Log the number of fields registered
    schema = dataset.get_field_schema(flat=True)
    field_name = actual_field_names[0] if actual_field_names else None

    if field_name:
        # Count how many detection fields were registered
        detection_fields = [
            f for f in schema
            if f.startswith(f"{field_name}.detections.") and not f.endswith(".detections")
        ]
        if detection_fields:
            logger.info(f"✓ Auto-registered {len(detection_fields)} custom COCO fields in schema")
            logger.debug(f"  Fields: {detection_fields[:10]}...")

    # Note: register_dynamic_fields() is no longer needed when using dynamic=True!
    # The fields are automatically registered during import

    # Add metadata and paths
    logger.info("Adding metadata and paths...")
    for sample in tqdm(dataset):
        fpath = Path(sample.filepath)
        tile_id = fpath.stem

        # Add GeoTIFF path if available
        if images_tif_dir.exists():
            tif_path = images_tif_dir / f"{tile_id}.tif"
            if tif_path.exists():
                sample["geotiff_path"] = str(tif_path)

        # Add AlphaEarth path
        ae_path = ae_dir / f"{tile_id}.tif"
        if ae_path.exists():
            sample["alpha_earth_path"] = str(ae_path)

        sample.save()

    # Promote fields to sample-level if requested
    if promote_fields:
        logger.info(f"Promoting fields to sample level: {promote_fields}")
        _promote_detection_fields_to_samples(dataset, promote_fields)

    # Add custom image-level metadata from COCO JSON
    # This includes any custom fields in the 'images' array that weren't imported by dynamic=True
    add_image_metadata_from_coco(dataset, str(json_path), skip_existing_fields=True, sample_fields=sample_fields)

    # Filter annotation fields if specified
    if annotation_fields is not None:
        for field_name in actual_field_names:
            if dataset.has_sample_field(field_name):
                filter_annotation_fields(dataset, annotation_fields, label_field=field_name)

    # Promote annotation fields to sample level if specified
    if promote_annotations_to_sample_fields:
        logger.info(f"Attempting to promote fields: {promote_annotations_to_sample_fields}")
        # Use the first available label field
        promoted = False
        for field_name in actual_field_names:
            if dataset.has_sample_field(field_name):
                logger.info(f"Using {field_name} for field promotion")
                promote_annotation_fields(dataset, promote_annotations_to_sample_fields, label_field=field_name)
                promoted = True
                break
        if not promoted:
            logger.warning(f"No label fields found for promotion. Expected one of: {actual_field_names}")

    # Exclude fields if requested
    if exclude_fields:
        logger.info(f"Excluding fields: {exclude_fields}")
        for field_name in exclude_fields:
            if field_name in dataset.get_field_schema():
                dataset.delete_sample_field(field_name)

    logger.info(f"Dataset '{dataset_name}' loaded with {len(dataset)} samples")
    return dataset, False  # Return tuple with was_loaded=False (new dataset created)


def _promote_detection_fields_to_samples(
    dataset: fo.Dataset,
    fields_to_promote: List[str],
    field_name: str = "categories_segmentations"
):
    """Promote detection-level fields to sample-level for visibility."""
    logger.info(f"Promoting {len(fields_to_promote)} fields from detections to samples...")

    for sample in tqdm(dataset):
        labels = getattr(sample, field_name, None)
        if not labels or not hasattr(labels, "detections") or len(labels.detections) == 0:
            continue

        # Use first detection's attributes
        first_det = labels.detections[0]

        for field in fields_to_promote:
            if hasattr(first_det, field):
                value = getattr(first_det, field)
                # Set at sample level
                sample[field] = value

        sample.save()

    logger.info(f"Promoted fields: {fields_to_promote}")


def visualize(
    data_dir: str,
    dataset_name: str,
    dataset_type: str = "COCODetectionDataset",
    label_types: Optional[Any] = None,
    label_field: str = "categories",
    compute_viz: bool = True,
    overwrite: bool = False,
    persistent: bool = True,
    max_samples: Optional[int] = None,
    opacity: float = 0.5,
    sample_fields: Optional[List[str]] = None,
    annotation_fields: Optional[List[str]] = None,
    promote_annotations_to_sample_fields: Optional[List[str]] = None,
    randomize: bool = False
) -> fo.Dataset:
    """
    Load and visualize a dataset with embeddings and UMAP.

    Args:
        data_dir: Root directory containing the dataset
        dataset_name: Name for the FiftyOne dataset
        dataset_type: Type of dataset ("COCODetectionDataset" or "FiftyOneImageClassificationDataset")
        label_types: For COCODetectionDataset, specify ["detections", "segmentations"] or "segmentations"
        label_field: Base name for label fields (default: "categories")
        compute_viz: Whether to compute UMAP visualization
        overwrite: Whether to overwrite existing dataset
        persistent: Whether to persist the dataset
        max_samples: Maximum number of samples to load
        opacity: Opacity for mask overlays
        sample_fields: List of image-level fields to import from COCO JSON
        annotation_fields: List of annotation fields to keep (embeddings always kept)
        promote_annotations_to_sample_fields: List of annotation fields to copy to sample level
        randomize: Whether to randomize sample order

    Returns:
        FiftyOne Dataset object
    """
    data_path = Path(data_dir)
    instances_path = data_path / "labels" / "instances.json"

    # Load dataset
    dataset, was_loaded = from_dir(  # Unpack tuple to get was_loaded flag
        data_path=data_path,
        dataset_name=dataset_name,
        dataset_type=dataset_type,
        label_types=label_types,
        label_field=label_field,
        overwrite=overwrite,
        persistent=persistent,
        max_samples=max_samples,
        randomize=randomize,
        sample_fields=sample_fields,
        annotation_fields=annotation_fields,
        promote_annotations_to_sample_fields=promote_annotations_to_sample_fields
    )

    # Note: mask_targets and opacity are controlled in the app UI, not as dataset properties
    # The FiftyOne app will automatically handle mask visualization

    # Load embeddings and compute visualizations
    # Skip if dataset was loaded from existing (not newly created) unless overwrite=True
    if compute_viz and (not was_loaded or overwrite):
        logger.info("Detecting and processing available embeddings...")

        # Detect all available embedding fields
        available_embeddings = detect_available_embeddings(dataset)

        if not available_embeddings:
            logger.warning("No embedding fields found in dataset")
            return dataset

        logger.info(f"Found {len(available_embeddings)} embedding fields:")
        for emb_name, emb_info in available_embeddings.items():
            logger.info(f"  - {emb_name}: {emb_info['level']} level, {emb_info['count']} samples")

        # Process each embedding field
        for emb_name, emb_info in available_embeddings.items():
            level = emb_info['level']
            label_field = emb_info.get('label_field')

            # Filter embeddings based on label field type
            if label_field:
                field_name = emb_info['field_name']
                # Skip detections embeddings when we have a segmentations field
                if 'segmentations' in label_field and 'detections' in field_name:
                    logger.info(f"Skipping {emb_name} (detections embedding in segmentations field)")
                    continue
                # Skip segmentations embeddings when we have a detections field
                if 'detections' in label_field and 'segmentations' in field_name:
                    logger.info(f"Skipping {emb_name} (segmentations embedding in detections field)")
                    continue

            # Create brain key from embedding name
            if label_field:
                # Detection-level embedding
                field_name = emb_info['field_name']
                # Extract the embedding type from field_name (e.g., segmentations, detections from ae_embeddings_segmentations_median)
                embedding_parts = field_name.replace('ae_embeddings_', '').split('_')
                embedding_type = embedding_parts[0]  # 'segmentations' or 'detections'

                # Check if label_field already contains the embedding type to avoid duplication
                if '_' in label_field and label_field.split('_')[-1] == embedding_type:
                    # Label field is like "categories_segmentations" and embedding type is "segmentations"
                    # Don't duplicate - just use the embedding field name
                    brain_key_base = field_name.replace('ae_embeddings_', '')
                else:
                    # Label field is like "categories" (no suffix) or has different type
                    # Include prefix to distinguish between multiple label fields
                    label_prefix = label_field.split('_')[-1] if '_' in label_field else label_field
                    brain_key_base = f"{label_prefix}_{field_name.replace('ae_embeddings_', '')}"
            else:
                # Sample-level embedding
                brain_key_base = emb_name.replace('ae_embeddings_', '')

            umap_brain_key = f"umap_{brain_key_base}"
            sim_brain_key = f"similarity_{brain_key_base}"
            uniqueness_field = f"uniqueness_{brain_key_base}"

            logger.info(f"\nProcessing {emb_name}...")

            # Create embeddings dictionary
            if label_field:
                # Detection-level
                embeddings_dict = create_embeddings_dict_from_field(
                    dataset, emb_info['field_name'], True, label_field
                )
            else:
                # Sample-level
                embeddings_dict = create_embeddings_dict_from_field(
                    dataset, emb_name, False
                )

            if not embeddings_dict:
                logger.warning(f"  No valid embeddings found for {emb_name}")
                continue

            logger.info(f"  Extracted embeddings for {len(embeddings_dict)} samples")

            try:
                # Compute visualizations based on level
                if level == "sample":
                    # Sample-level visualization
                    logger.info(f"  Computing sample-level UMAP: {umap_brain_key}")
                    fob.compute_visualization(
                        dataset,
                        embeddings=embeddings_dict,
                        method="umap",
                        brain_key=umap_brain_key,
                        verbose=False,
                        create_index=True,
                        seed=42
                    )

                    # Compute similarity index
                    logger.info(f"  Computing sample-level similarity: {sim_brain_key}")
                    fob.compute_similarity(
                        dataset,
                        embeddings=embeddings_dict,
                        brain_key=sim_brain_key,
                        verbose=False
                    )

                    # Compute uniqueness
                    logger.info(f"  Computing sample-level uniqueness: {uniqueness_field}")
                    fob.compute_uniqueness(
                        dataset,
                        uniqueness_field=uniqueness_field,
                        similarity_index=sim_brain_key
                    )

                else:
                    # Detection-level visualization
                    logger.info(f"  Computing detection-level UMAP: {umap_brain_key}")
                    fob.compute_visualization(
                        dataset,
                        patches_field=label_field,
                        embeddings=embeddings_dict,
                        method="umap",
                        brain_key=umap_brain_key,
                        verbose=False,
                        create_index=True,
                        seed=42
                    )

                    # Compute similarity index
                    logger.info(f"  Computing detection-level similarity: {sim_brain_key}")
                    fob.compute_similarity(
                        dataset,
                        patches_field=label_field,
                        embeddings=embeddings_dict,
                        brain_key=sim_brain_key,
                        verbose=False
                    )

                logger.info(f"  ✓ Completed {emb_name}")

            except Exception as e:
                logger.error(f"  Failed to process {emb_name}: {e}")
                continue

        logger.info("\nVisualization complete!")
        logger.info("Brain keys created:")
        for emb_name in available_embeddings:
            if 'ae_embeddings_' in emb_name:
                base = emb_name.split('.')[-1] if '.' in emb_name else emb_name
                base = base.replace('ae_embeddings_', '')
                logger.info(f"  - umap_{base}")
                logger.info(f"  - similarity_{base}")
        logger.info("Tips:")
        logger.info("- Use the 'Embeddings' panel to explore different UMAP visualizations")
        logger.info("- Each embedding type has its own brain key for independent visualization")
    elif was_loaded and compute_viz and not overwrite:
        # Dataset was loaded from existing and compute_viz was requested but skipped
        logger.info("Dataset loaded from existing - skipping brain computations")
        logger.info("Brain runs already exist from previous creation")
        existing_runs = dataset.list_brain_runs()
        if existing_runs:
            logger.info(f"Existing brain runs: {existing_runs}")

    return dataset