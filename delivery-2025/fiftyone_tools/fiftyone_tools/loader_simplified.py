"""Simplified version of register_dynamic_fields using get_dynamic_field_schema()."""

import fiftyone as fo
from fiftyone import StringField, FloatField, IntField, BooleanField, ListField
from typing import Optional, Dict
from loguru import logger


def register_dynamic_fields_simplified(
    dataset: fo.Dataset,
    field_name: str = "categories_segmentations",
    field_type_overrides: Optional[Dict[str, type]] = None
) -> int:
    """
    Simplified version: Register dynamic fields using get_dynamic_field_schema().

    This version is much simpler and more robust:
    - No need to iterate through samples
    - Automatically finds ALL dynamic fields
    - Uses FiftyOne's built-in type detection
    - Optionally override specific field types for safety

    Args:
        dataset: FiftyOne dataset
        field_name: Detection field name (e.g., "categories_segmentations")
        field_type_overrides: Optional dict to override specific field types

    Returns:
        Number of fields registered
    """
    logger.info("Detecting dynamic fields using get_dynamic_field_schema()...")

    # Get all dynamic fields in the dataset
    dynamic_schema = dataset.get_dynamic_field_schema()

    if not dynamic_schema:
        logger.info("No dynamic fields found")
        return 0

    # Filter for fields matching our target field_name pattern
    target_prefix = f"{field_name}.detections."
    relevant_fields = {
        path: field_obj for path, field_obj in dynamic_schema.items()
        if path.startswith(target_prefix)
    }

    if not relevant_fields:
        # Try alternative field name
        alt_field_name = field_name.replace("_segmentations", "_detections")
        alt_prefix = f"{alt_field_name}.detections."
        relevant_fields = {
            path: field_obj for path, field_obj in dynamic_schema.items()
            if path.startswith(alt_prefix)
        }
        if relevant_fields:
            logger.info(f"Using alternative field name: {alt_field_name}")
        else:
            logger.info(f"No dynamic fields found for '{field_name}'")
            return 0

    # Default field type overrides for safety
    # (Some fields must be specific types to avoid errors)
    if field_type_overrides is None:
        field_type_overrides = {
            # Categorical fields MUST be StringField
            'fylke': StringField,
            'kommune': StringField,
            'bioklimatisk_sone': StringField,
            'bioklimatisk_seksjon': StringField,
            'rgb_project': StringField,
            'dtm_project': StringField,
            'class_1': StringField,
            'class_2': StringField,
            'class_3': StringField,
            'uncertainty_category': StringField,
            'supercategory': StringField,
            'field_names': StringField,

            # Ensure integer fields
            'rgb_year': IntField,
            'dtm_year': IntField,
            'class_id': IntField,
            'geom_id': IntField,
            'iscrowd': IntField,

            # Boolean fields
            'has_mask': BooleanField,
            'STRICT': BooleanField,
        }

    logger.info(f"Found {len(relevant_fields)} dynamic fields to register")

    # Register each field
    registered_count = 0
    for field_path, field_obj in relevant_fields.items():
        # Extract just the field name
        field_name_only = field_path.split('.')[-1]

        # Skip if already registered
        if dataset.has_sample_field(field_path):
            logger.debug(f"  {field_name_only} already registered")
            continue

        # Determine field type
        if field_name_only in field_type_overrides:
            # Use override if specified
            field_type = field_type_overrides[field_name_only]
        else:
            # Use the type from dynamic schema
            field_type = type(field_obj)

        # Register the field
        logger.info(f"  Registering {field_name_only} as {field_type.__name__}")
        dataset.add_sample_field(field_path, field_type)
        registered_count += 1

    logger.info(f"✓ Registered {registered_count} fields in schema")

    # Verify by checking remaining dynamic fields
    remaining_dynamic = dataset.get_dynamic_field_schema()
    remaining_count = len([p for p in remaining_dynamic if p.startswith(target_prefix)])
    if remaining_count > 0:
        logger.info(f"  Note: {remaining_count} fields remain dynamic (may be special fields)")

    return registered_count


# Example usage comparison
if __name__ == "__main__":
    # Load a dataset
    dataset_name = "predictions_rasmark_review_v2"
    dataset = fo.load_dataset(dataset_name)

    # Show before state
    dynamic_before = dataset.get_dynamic_field_schema()
    print(f"\nDynamic fields before: {len(dynamic_before)}")

    # Show some example fields
    example_fields = list(dynamic_before.keys())[:5]
    print(f"Examples: {example_fields}")

    # Register all dynamic fields
    count = register_dynamic_fields_simplified(dataset)
    print(f"\nRegistered {count} fields")

    # Show after state
    dynamic_after = dataset.get_dynamic_field_schema()
    print(f"Dynamic fields after: {len(dynamic_after)}")

    # The simplified version is:
    # 1. More robust (no sample iteration)
    # 2. More complete (finds ALL dynamic fields)
    # 3. Simpler code (leverages FiftyOne's API)
    # 4. Faster (single API call vs iteration)